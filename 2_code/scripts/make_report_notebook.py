"""Build the results notebook, whose code reads the measured artifacts.

The training notebook (``3_notebooks/oil_palm_detection.ipynb``) runs the pipeline and is
meant to be executed on Colab. This script writes a second, much lighter notebook,
``3_notebooks/results_report.ipynb``, whose only job is to present what the pipeline
produced: it loads the JSON and CSV files under ``6_results/`` and ``5_models/`` and
renders every table and figure of the report. It needs no GPU and runs in seconds, so it
can be executed and committed with its outputs visible.

Cells carry ``slideshow`` metadata, so the same notebook exports to a reveal.js deck:

    jupyter nbconvert --to slides 3_notebooks/results_report.ipynb

Usage:
    python -m scripts.make_report_notebook
"""
from __future__ import annotations

import nbformat as nbf

from src.utils.common import get_logger, resolve

LOGGER = get_logger(__name__)

HEADER = '''import ast
import json
import statistics
import sys
from pathlib import Path

import pandas as pd
from IPython.display import Image, Markdown, display

# The notebook lives in 3_notebooks/; the code it imports lives in 2_code/, whose name is
# not a valid Python identifier, so the directory is added to the path explicitly.
ROOT = Path.cwd().parent if Path.cwd().name == "3_notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "2_code"))

pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 200)


def load(relative: str) -> dict:
    """Read one artifact, returning an empty dict when it has not been produced."""
    path = ROOT / relative
    if not path.exists():
        print(f"missing: {relative}")
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def table(rows: list[dict], caption: str = "") -> None:
    """Render a list of records as a table, with an optional caption."""
    if caption:
        display(Markdown(f"**{caption}**"))
    display(pd.DataFrame(rows))


def figure(name: str, width: int = 900) -> None:
    """Display a figure from 6_results/figures/."""
    path = ROOT / "6_results" / "figures" / name
    if path.exists():
        display(Image(filename=str(path), width=width))
    else:
        print(f"missing figure: {name}")


print("project root:", ROOT)
'''

ENVIRONMENT = '''results = load("6_results/logs/tuned_results.json")
hardware = results.get("hardware", {})
table([{"item": k, "value": v} for k, v in hardware.items()],
      "Measurement environment, as recorded by the training run")
'''

DATASET = '''inspection = load("6_results/logs/dataset_inspection.json")
split = load("6_results/logs/split_manifest_report.json")

rows = []
for name, entry in sorted(split.get("split_summary", {}).items()):
    rows.append({
        "split": name,
        "images": entry.get("n"),
        "positives": entry.get("positives"),
        "positive rate": entry.get("pos_rate"),
        "mean annotator score": entry.get("mean_score"),
    })
table(rows, "Split composition (grouped stratified split over near-duplicate groups)")

leakage = {k: split.get(k) for k in (
    "max_hamming", "near_duplicate_pairs", "groups_total", "groups_with_more_than_one",
    "images_in_multi_groups", "largest_group", "groups_with_conflicting_labels",
    "groups_split_across_sets")}
table([{"quantity": k, "value": v} for k, v in leakage.items()],
      "Near-duplicate analysis. groups_split_across_sets must be 0: it is asserted in code")
'''

DATASET_FIGS = '''figure("class_examples.png")
figure("dataset_distribution.png")
'''

AUGMENT = '''figure("augmentation_samples.png")
'''

TRAINING = '''def training_row(run: str) -> dict:
    """One row of Table A, read from <run>_results.json."""
    data = load(f"6_results/logs/{run}_results.json")
    if not data:
        return {"run": run}
    summary = data.get("training_summary", {})
    val = data.get("val_metrics_at_threshold", {})
    test = data.get("test_metrics_at_threshold", {})
    return {
        "run": run,
        "epochs": summary.get("epochs_run"),
        "best epoch": summary.get("best_epoch"),
        "train time (s)": summary.get("total_time_s"),
        "checkpoint (MB)": summary.get("checkpoint_mb"),
        "threshold (val)": round(data.get("threshold", float("nan")), 4),
        "val F1": val.get("f1_pos"),
        "test accuracy": test.get("accuracy"),
        "test F1": test.get("f1_pos"),
        "test F1 macro": test.get("f1_macro"),
        "test PR-AUC": test.get("pr_auc"),
        "test ROC-AUC": test.get("roc_auc"),
    }


table([training_row("baseline"), training_row("tuned")],
      "Part A: baseline versus tuned. The decision threshold is selected on validation "
      "only and then applied unchanged to test")

# The headline number hides where the errors are: agreement among the annotators is
# itself a predictor of whether the model is right.
by_score = load("6_results/logs/tuned_results.json").get("test_by_annotator_score", {})
rows = [{"annotator score": band, **{k: v for k, v in entry.items()
                                     if k in ("n", "accuracy", "f1_pos", "recall_pos")}}
        for band, entry in by_score.items()]
table(rows, "Test performance split by how much the annotators agreed")
'''

TRAINING_FIGS = '''figure("training_curves.png")
figure("confusion_and_threshold.png")
'''

ABLATIONS = '''runs = ["baseline", "abl_architecture", "abl_no_class_weights", "abl_minimal_aug", "tuned"]
seeds = {"": 42, "_seed7": 7, "_seed123": 123}
rows = []
for run in runs:
    row = {"run": run}
    values = []
    for suffix, seed in seeds.items():
        data = load(f"6_results/logs/{run}{suffix}_results.json")
        metrics = data.get("test_metrics_at_threshold", {})
        # F1 is recomputed from the integer counts: the stored float carries the
        # rounding error of the division that produced it.
        tp, fp, fn = metrics.get("tp"), metrics.get("fp"), metrics.get("fn")
        f1 = 2 * tp / (2 * tp + fp + fn) if None not in (tp, fp, fn) else None
        row[f"seed {seed}"] = None if f1 is None else round(f1, 4)
        if f1 is not None:
            values.append(f1)
    row["mean"] = round(statistics.fmean(values), 4) if values else None
    row["SD"] = round(statistics.stdev(values), 4) if len(values) > 1 else None
    rows.append(row)
table(rows, "Ablations: each row changes exactly one factor, under three seeds. Every "
            "difference below is judged against the SD column, not against one seed")
'''

STATISTICS = '''stats = load("6_results/logs/statistical_analysis.json")

rows = []
for item in stats.get("paired_comparisons", []):
    diff = item.get("f1_pos_diff", {})
    mcnemar = item.get("mcnemar", {})
    rows.append({
        "comparison": f"{item.get('reference')} -> {item.get('candidate')}",
        "factor": item.get("factor"),
        "dF1": round(diff.get("diff", float("nan")), 4),
        "95% CI low": round(diff.get("low", float("nan")), 4),
        "95% CI high": round(diff.get("high", float("nan")), 4),
        "ref right / cand right": f"{mcnemar.get('a_right_b_wrong')} / {mcnemar.get('a_wrong_b_right')}",
        "McNemar p": round(mcnemar.get("p_value", float("nan")), 4),
    })
table(rows, f"Paired bootstrap over the test set ({stats.get('n_boot')} resamples) and "
            "McNemar's exact test, on the reference seed. An interval that spans zero means "
            "this pair of checkpoints does not establish the difference")

table([{"run": run,
        "temperature": round(entry.get("temperature", float("nan")), 3),
        "ECE before": round(entry.get("ece_before", float("nan")), 4),
        "ECE after": round(entry.get("ece_after", float("nan")), 4),
        "Brier before": round(entry.get("brier_before", float("nan")), 4),
        "Brier after": round(entry.get("brier_after", float("nan")), 4)}
       for run, entry in (stats.get("calibration") or {}).items()],
      "Temperature scaling, fitted on validation. It changes no ranking, so F1 and the "
      "AUCs are untouched; it only makes the reported confidences readable as probabilities")
'''

STATISTICS_FIGS = '''figure("seed_variability.png")
figure("reliability_diagram.png")
'''

ONNX = '''verify = load("5_models/onnx/verify_tuned.json")
table([{"quantity": k, "value": v} for k, v in verify.get("parity", {}).items()],
      "Part B: PyTorch versus ONNX Runtime agreement on the same inputs")
table([{"batch size": k, "output shape": v}
       for k, v in verify.get("dynamic_axes_output_shapes", {}).items()],
      "dynamic_axes: one exported graph accepts any batch size")
table(verify.get("benchmark", []),
      "Latency and throughput, same thread count for both engines")
'''

GRADCAM = '''gradcam = load("6_results/logs/gradcam_tuned.json")

# The quantitative summary is stored with (metric, statistic) keys; it is pivoted back
# into one row per outcome so that true positives and errors can be compared directly.
by_outcome: dict[str, dict] = {}
for key, values in gradcam.get("quantitative_by_outcome", {}).items():
    metric, statistic = (ast.literal_eval(key) if key.startswith("(")
                         else (key, "mean"))
    for outcome, value in values.items():
        by_outcome.setdefault(outcome, {})[f"{metric} ({statistic})"] = value
table([{"outcome": k, **v} for k, v in by_outcome.items()],
      "Part C: where the activation mass falls, by outcome")

overall = gradcam.get("quantitative_overall", {})
check = gradcam.get("cross_check_hooks_vs_functional", {})
table([{"quantity": "images measured", "value": gradcam.get("quant_samples")},
       *[{"quantity": k, "value": v} for k, v in overall.items()],
       {"quantity": "hooks vs functional, max abs diff",
        "value": check.get("max_abs_diff_hooks_vs_functional")},
       {"quantity": "hooks vs functional, correlation", "value": check.get("correlation")}],
      "The implementation is cross-checked against an independent functional one")

figure("gradcam_cases_tuned.png")
path = ROOT / "6_results" / "logs" / "gradcam_cases_tuned.csv"
if path.exists():
    display(Markdown("**The cases shown above**"))
    display(pd.read_csv(path))
'''

API = '''stress = load("6_results/stress/stress_results.json")
table(stress.get("scenarios", []),
      "Part D: stress test. The blocking endpoint exists only to measure what happens "
      "when the event loop is blocked, and is disabled unless explicitly enabled")
'''

QUANT = '''quant = load("5_models/quant/quantization_results.json")
table(quant.get("comparison", []),
      "Task 2: size, CPU latency and accuracy of each precision format")
table([{"quantity": k, "value": v} for k, v in {
        "calibration samples": quant.get("calibration", {}).get("n_samples"),
        "calibration split": quant.get("calibration", {}).get("split_used"),
        "reduce_range": quant.get("reduce_range"),
        "VNNI detected": quant.get("vnni_detected"),
        "threads": quant.get("threads"),
        "latency measurement": quant.get("latency_source", {}).get("note"),
      }.items()],
      "How the comparison was made. Calibration uses training images only")
figure("quantization_pareto.png")
'''

CROSSDOMAIN = '''cross = load("6_results/logs/crossdomain_results.json")
chain = cross.get("shift_chain", {}).get("tuned", {})

rows = []
for key, label in cross.get("domains", {}).items():
    entry = chain.get(key, {})
    auc = entry.get("roc_auc", {})
    rows.append({"evaluation set": label,
                 "n": entry.get("n"),
                 "ROC-AUC": round(auc.get("estimate", float("nan")), 3),
                 "precision": round(entry.get("precision_pos", float("nan")), 3),
                 "recall": round(entry.get("recall_pos", float("nan")), 3),
                 "F1": round(entry.get("f1_pos", float("nan")), 4)})
table(rows, "Each step adds exactly one factor to the previous one. D1 to D2 changes the "
            "sensor; D2 to D3 changes only the continent, because both share sensor, "
            "resolution, processing and label source")
'''

CROSSDOMAIN_ADAPT = '''cross = load("6_results/logs/crossdomain_results.json")
adaptation = cross.get("adaptation", {})

rows = []
for key, label, needed in (
    ("zero_shot", "zero-shot, source threshold", "none"),
    ("zero_shot_local_threshold", "zero-shot, threshold refitted locally", "a handful"),
    ("colour_standardised", "colour standardisation to source statistics", "none"),
):
    entry = adaptation.get(key, {})
    rows.append({"strategy": label,
                 "ROC-AUC": round(entry.get("roc_auc", {}).get("estimate", float("nan")), 3),
                 "F1": round(entry.get("f1_pos", float("nan")), 4),
                 "labels needed": needed})
for shots, entry in sorted((adaptation.get("few_shot") or {}).items(), key=lambda kv: int(kv[0])):
    rows.append({"strategy": f"few-shot fine-tuning, k = {shots}",
                 "ROC-AUC": round(entry.get("roc_auc_mean", float("nan")), 3),
                 "F1": round(entry.get("f1_pos_mean", float("nan")), 4),
                 "labels needed": shots})
table(rows, f"Adaptation, evaluated on {len(adaptation.get('evaluation_tiles', []))} map tiles "
            "never used for adaptation. Refitting the threshold alone costs no weights and "
            "recovers most of the loss")

figure("crossdomain_shift_chain.png")
figure("probability_map_peru_amazon.png")
'''

#: (slide type, kind, source) for every cell, in order.
CELLS: list[tuple[str, str, str]] = [
    ("slide", "md", "# Detecting oil palm plantations in satellite imagery\n\n"
                    "### Assignment VI -- Deep Learning and Neural Networks\n\n"
                    "Universidad Nacional Mayor de San Marcos -- Team 04\n\n"
                    "Walter Jhon Leiva Duran &middot; Brigitte Stefany Chavez Herrera &middot; "
                    "Jean Carlos Perez Vega &middot; Elvis Candia Ochoa"),
    ("notes", "md", "This notebook does not train anything. It reads the artifacts written by the "
                    "pipeline and renders the tables and figures of the report, so that every "
                    "number shown here can be traced to a file under `6_results/` or `5_models/`."),
    ("skip", "code", HEADER),
    ("slide", "md", "## Where the measurements were taken\n\n"
                    "Every latency figure in this report comes from the machine described below, "
                    "with a fixed thread count, so that differences between engines are "
                    "attributable to the engine and not to the hardware."),
    ("fragment", "code", ENVIRONMENT),
    ("slide", "md", "## The dataset and the leakage problem\n\n"
                    "The WiDS 2019 tiles are Planet imagery at 3 m/px over Borneo. Neighbouring "
                    "tiles overlap, so an ordinary random split leaks: the same plantation can "
                    "appear in train and in test. Images are grouped by perceptual hash and the "
                    "split is made over the *groups*, which is asserted in code."),
    ("fragment", "code", DATASET),
    ("slide", "md", "## What the classes look like"),
    ("fragment", "code", DATASET_FIGS),
    ("slide", "md", "## Augmentations written for this problem\n\n"
                    "Satellite tiles have no canonical orientation, so all eight symmetries of the "
                    "square apply without interpolation; synthetic haze imitates the thin cloud "
                    "that Planet composites carry."),
    ("fragment", "code", AUGMENT),
    ("slide", "md", "## Part A -- baseline versus tuned"),
    ("fragment", "code", TRAINING),
    ("subslide", "code", TRAINING_FIGS),
    ("slide", "md", "## Which change actually mattered\n\n"
                    "The baseline and the tuned recipe differ in several factors at once, so the "
                    "gap between them cannot be attributed to any single one. Each ablation "
                    "changes exactly one factor, over several seeds."),
    ("fragment", "code", ABLATIONS),
    ("slide", "md", "## How large are these differences really?\n\n"
                    "Two sources of spread, measured separately: between seeds, which is the "
                    "training procedure, and within one test set, which is the measurement. "
                    "The headline improvement does not reach significance on a single pair of "
                    "checkpoints, and that is reported rather than hidden."),
    ("fragment", "code", STATISTICS),
    ("subslide", "code", STATISTICS_FIGS),
    ("slide", "md", "## Part B -- export to ONNX and inference engines"),
    ("fragment", "code", ONNX),
    ("slide", "md", "## Part C -- Grad-CAM\n\n"
                    "The activation map is computed on the logit, not on the softmax probability, "
                    "and is read as evidence about *where* the model looked, not as a segmentation."),
    ("fragment", "code", GRADCAM),
    ("slide", "md", "## Part D -- the asynchronous service under load"),
    ("fragment", "code", API),
    ("slide", "md", "## Task 2 -- post-training quantization"),
    ("fragment", "code", QUANT),
    ("slide", "md", "## Does it transfer to another continent and another sensor?\n\n"
                    "A model trained on Borneo at 3 m/px, applied without retraining to the "
                    "Peruvian Amazon at 10 m/px, against an independent published map."),
    ("fragment", "code", CROSSDOMAIN),
    ("subslide", "md", "### What it takes to make it work there\n\n"
                       "The ranking transfers; the decision threshold does not. One scalar "
                       "re-estimated on held-out tiles recovers most of the loss, and 128 "
                       "labelled patches get close to in-domain performance."),
    ("fragment", "code", CROSSDOMAIN_ADAPT),
]


def main() -> None:
    notebook = nbf.v4.new_notebook()
    notebook.cells = []
    for slide_type, kind, source in CELLS:
        make = nbf.v4.new_markdown_cell if kind == "md" else nbf.v4.new_code_cell
        cell = make(source)
        cell.metadata["slideshow"] = {"slide_type": slide_type}
        notebook.cells.append(cell)
    notebook.metadata.update({
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    })
    out = resolve("3_notebooks/results_report.ipynb")
    out.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, str(out))
    LOGGER.info("%s written (%d cells)", out, len(notebook.cells))


if __name__ == "__main__":
    main()
