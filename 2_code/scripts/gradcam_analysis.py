"""Generate and analyse Grad-CAM explanations on the test split.

Produces the qualitative case study (two high-confidence true positives, plus errors and
low-confidence cases) and a quantitative analysis of where the model's attention
concentrates, comparing correct predictions with errors.

Usage:
    python -m scripts.gradcam_analysis --experiment tuned
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from scripts.export_onnx import load_trained
from src.data.dataset import OilPalmDataset
from src.data.transforms import build_transforms
from src.gradcam.gradcam import GradCAM, gradcam_functional, overlay_heatmap
from src.models.factory import feature_module
from src.utils.common import ensure_dir, get_logger, load_config, read_json, resolve, save_json, set_seed, under
from src.utils.plotting import apply_report_style

LOGGER = get_logger(__name__)

#: Case categories, in display order, with their figure labels.
CASE_LABELS = {
    "true_positives": "true positive",
    "false_negatives": "false negative",
    "false_positives": "false positive",
    "low_confidence": "low confidence",
}


def select_cases(predictions: pd.DataFrame, threshold: float) -> dict[str, pd.DataFrame]:
    """Select the qualitative cases from the test predictions.

    Args:
        predictions: test predictions with columns ``label``, ``pred`` and ``prob``.
        threshold: decision threshold selected on validation.

    Returns:
        Mapping case category -> up to two rows of ``predictions``.
    """
    predictions = predictions.copy()
    predictions["correct"] = predictions.pred == predictions.label
    # Confidence in the predicted class, not merely the positive-class probability.
    predictions["confidence"] = np.where(predictions.pred == 1, predictions.prob, 1 - predictions.prob)
    positives = predictions[(predictions.label == 1) & predictions.correct]
    return {
        "true_positives": positives.nlargest(2, "prob"),
        "false_negatives": predictions[(predictions.label == 1) & ~predictions.correct].nsmallest(2, "prob"),
        "false_positives": predictions[(predictions.label == 0) & ~predictions.correct].nlargest(2, "prob"),
        "low_confidence": predictions.assign(dist=(predictions.prob - threshold).abs()).nsmallest(2, "dist"),
    }


def structure_score(cam: np.ndarray, image: np.ndarray) -> dict[str, float]:
    """Quantify whether the heatmap concentrates on linear structures (plantation roads).

    Oil palm plantations are recognisable by their grid of access roads, which produce
    strong edges. The heatmap mass on edge pixels (Sobel magnitude above the 85th
    percentile) is compared with that of a uniform map: a ratio above 1 indicates that the
    model attends to the structure rather than to the homogeneous background.

    Args:
        cam: heatmap of shape ``(H, W)``.
        image: RGB uint8 image of shape ``(H, W, 3)``.

    Returns:
        Edge mass, edge pixel fraction, their ratio and the concentration of the map.
    """
    import cv2

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    sobel = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    edges = sobel > np.percentile(sobel, 85)
    cam_norm = cam / max(cam.sum(), 1e-8)
    mass_on_edges = float(cam_norm[edges].sum())
    uniform = float(edges.mean())
    return {
        "cam_mass_on_edges": round(mass_on_edges, 4),
        "edge_pixel_fraction": round(uniform, 4),
        "edge_focus_ratio": round(mass_on_edges / max(uniform, 1e-8), 3),
        # Mass held by the hottest 10% of pixels: 0.10 for a uniform map, 1.00 when all the
        # weight sits in a tenth of the image. This measures concentration, not area
        # (counting pixels above the 90th percentile would always give 0.10 by definition).
        "cam_concentration": round(float(cam_norm[cam_norm >= np.percentile(cam_norm, 90)].sum()), 4),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Grad-CAM case study and quantitative attention analysis")
    parser.add_argument("--experiment", default="tuned", choices=["baseline", "tuned"])
    parser.add_argument("--quant-samples", type=int, default=200,
                        help="number of test images in the quantitative analysis")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = get_logger(__name__, log_file="6_results/logs/gradcam_run.log")
    apply_report_style()

    cfg = load_config()
    set_seed(cfg["seed"])
    data_cfg = cfg["data"]
    class_names = list(data_cfg["class_names"])
    positive = class_names[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, exp_cfg, _ = load_trained(cfg, args.experiment, device.type)
    target_layer = feature_module(model, exp_cfg["arch"])
    logger.info("Grad-CAM target layer: %s", type(target_layer).__name__)

    results = read_json(f"6_results/logs/{args.experiment}_results.json")
    if results is None:
        raise SystemExit(f"Missing 6_results/logs/{args.experiment}_results.json. Run scripts.train first.")
    threshold = results["threshold"]
    predictions = pd.read_csv(resolve(f"6_results/logs/{args.experiment}_test_predictions.csv"))

    raw_root = resolve(data_cfg["raw_root"])
    eval_tf = build_transforms("test", data_cfg)
    full_ds = OilPalmDataset(data_cfg["manifest"], data_cfg["raw_root"], "test", eval_tf)
    path_to_index = {p: i for i, p in enumerate(full_ds.paths)}

    def load_pair(rel_path: str) -> tuple[torch.Tensor, np.ndarray]:
        """Return the normalised tensor and the original RGB uint8 image."""
        from PIL import Image

        tensor, _ = full_ds[path_to_index[rel_path]]
        with Image.open(under(raw_root, rel_path)) as im:
            original = np.asarray(im.convert("RGB"))
        return tensor, original

    cases = select_cases(predictions, threshold)
    cam_engine = GradCAM(model, target_layer)
    records: list[dict] = []
    panels: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, pd.Series]] = []

    for case_name, frame in cases.items():
        for _, row in frame.iterrows():
            tensor, original = load_pair(row.path)
            batch = tensor.unsqueeze(0).to(device)
            # The positive class is always explained, so that maps are comparable across cases.
            cam, logits = cam_engine(batch, class_index=1)
            cam = cam[0]
            stats = structure_score(cam, original)
            records.append({
                "case": case_name, "path": row.path, "original_id": row.original_id,
                "label": class_names[int(row.label)], "prediction": class_names[int(row.pred)],
                "prob_oil_palm": round(float(row.prob), 4), "annotator_score": float(row.score),
                "year": int(row.year), **stats,
            })
            panels.append((case_name, original, cam, overlay_heatmap(original, cam), row))
    cam_engine.close()

    # Cross-check: the stateless variant used by the API must produce the same map.
    tensor, _ = load_pair(panels[0][4].path)
    functional = gradcam_functional(model, target_layer, tensor.unsqueeze(0).to(device), class_index=1)[0]
    agreement = {
        "max_abs_diff_hooks_vs_functional": float(np.abs(functional - panels[0][2]).max()),
        "correlation": float(np.corrcoef(functional.ravel(), panels[0][2].ravel())[0, 1]),
    }
    logger.info("Hook-based vs functional Grad-CAM: %s", agreement)

    # Quantitative analysis, separating correct predictions from errors. A random test
    # sample contains almost no errors at this accuracy level and would not allow the two
    # groups to be compared, so ALL errors are included plus a random sample of hits.
    errors = predictions[predictions.pred != predictions.label]
    hits = predictions[predictions.pred == predictions.label]
    n_hits = max(0, min(args.quant_samples, len(predictions)) - len(errors))
    sample = pd.concat([errors, hits.sample(min(n_hits, len(hits)), random_state=cfg["seed"])])
    logger.info("Quantitative sample: %d errors (all) + %d correct predictions",
                len(errors), len(sample) - len(errors))
    quant: list[dict] = []
    cam_engine = GradCAM(model, target_layer)
    for _, row in sample.iterrows():
        tensor, original = load_pair(row.path)
        cam, _ = cam_engine(tensor.unsqueeze(0).to(device), class_index=1)
        quant.append({
            "label": int(row.label), "prediction": int(row.pred),
            "correct": int(row.label == row.pred), **structure_score(cam[0], original),
        })
    cam_engine.close()
    quant_frame = pd.DataFrame(quant)
    cols = ["edge_focus_ratio", "cam_mass_on_edges", "cam_concentration"]
    by_outcome = quant_frame.groupby(["label", "correct"])[cols].agg(["mean", "count"]).round(3)
    # Direct comparison of correct predictions versus errors.
    by_correct = quant_frame.groupby("correct")[cols].agg(["mean", "std", "count"]).round(3)
    logger.info("\nHeatmap focus by outcome:\n%s", by_outcome.to_string())
    logger.info("\nCorrect (1) versus errors (0):\n%s", by_correct.to_string())

    # Figure with the qualitative cases.
    out_dir = ensure_dir(cfg["paths"]["figures"])
    show = [p for p in panels if p[0] in ("true_positives", "false_negatives", "false_positives")][:6]
    fig, axes = plt.subplots(2, len(show), figsize=(2.9 * len(show), 6.6), constrained_layout=True,
                             squeeze=False)
    for col, (case_name, original, cam, blended, row) in enumerate(show):
        axes[0, col].imshow(original)
        axes[0, col].set_title(
            f"{CASE_LABELS.get(case_name, case_name)}\n"
            f"actual: {class_names[int(row.label)]} · predicted: {class_names[int(row.pred)]}\n"
            f"p({positive}) = {row.prob:.3f}", fontsize=8)
        axes[0, col].axis("off")
        axes[1, col].imshow(blended)
        axes[1, col].set_title(f"Grad-CAM for class {positive}", fontsize=8)
        axes[1, col].axis("off")
    fig.suptitle(
        f"Grad-CAM on the final convolutional feature map ({exp_cfg['arch']})\n"
        f"top row: input tile · bottom row: heatmap overlay (red = raises the {positive} logit)",
        fontsize=10)
    figure_path = out_dir / f"gradcam_cases_{args.experiment}.png"
    fig.savefig(figure_path)
    plt.close(fig)

    frame = pd.DataFrame(records)
    frame.to_csv(resolve(f"6_results/logs/gradcam_cases_{args.experiment}.csv"), index=False)
    save_json({
        "experiment": args.experiment, "arch": exp_cfg["arch"],
        "target_layer": type(target_layer).__name__, "threshold": threshold,
        "cases": records, "cross_check_hooks_vs_functional": agreement,
        "quantitative_by_outcome": json.loads(by_outcome.to_json()),
        "quantitative_hits_vs_errors": json.loads(by_correct.to_json()),
        "quantitative_overall": quant_frame[["edge_focus_ratio", "cam_mass_on_edges"]].mean().round(4).to_dict(),
        "quant_samples": len(quant_frame),
    }, f"6_results/logs/gradcam_{args.experiment}.json")
    logger.info("\n%s", frame[["case", "label", "prediction", "prob_oil_palm", "edge_focus_ratio"]].to_string(index=False))
    logger.info("Figure written to %s", figure_path)


if __name__ == "__main__":
    main()
