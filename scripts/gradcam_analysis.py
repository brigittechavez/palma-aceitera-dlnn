"""Fase 4: genera y analiza los mapas Grad-CAM exigidos por la parte C del enunciado.

Produce cuatro casos: dos verdaderos positivos de alta confianza y dos fallos o casos de
baja confianza, más un análisis cuantitativo de dónde se concentra la atención del modelo.

Uso:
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

from src.data.dataset import OilPalmDataset
from src.data.transforms import build_transforms
from src.gradcam.gradcam import GradCAM, gradcam_functional, overlay_heatmap
from src.models.factory import feature_module
from src.utils.plotting import apply_report_style
from src.utils.common import ensure_dir, get_logger, load_config, resolve, save_json, set_seed
from scripts.export_onnx import load_trained

LOGGER = get_logger(__name__)
CLASS_NAMES = {0: "sin_palma", 1: "con_palma"}


def select_cases(predictions: pd.DataFrame, threshold: float) -> dict[str, pd.DataFrame]:
    """Elige los casos que pide el enunciado a partir de las predicciones de test."""
    predictions = predictions.copy()
    predictions["correct"] = predictions.pred == predictions.label
    # Confianza en la clase predicha, no solo la probabilidad de la positiva.
    predictions["confidence"] = np.where(predictions.pred == 1, predictions.prob, 1 - predictions.prob)
    positives = predictions[(predictions.label == 1) & predictions.correct]
    return {
        "verdaderos_positivos": positives.nlargest(2, "prob"),
        "falsos_negativos": predictions[(predictions.label == 1) & ~predictions.correct].nsmallest(2, "prob"),
        "falsos_positivos": predictions[(predictions.label == 0) & ~predictions.correct].nlargest(2, "prob"),
        "baja_confianza": predictions.assign(dist=(predictions.prob - threshold).abs()).nsmallest(2, "dist"),
    }


def structure_score(cam: np.ndarray, image: np.ndarray) -> dict[str, float]:
    """Cuantifica si el mapa se concentra en estructuras lineales (calles de plantación).

    Las plantaciones de palma se reconocen por su retícula de caminos de acceso, que son
    bordes marcados. Se compara la energía del mapa sobre los píxeles de borde (detectados
    con Sobel) contra la que tendría un mapa uniforme: un valor mayor que 1 indica que el
    modelo mira la estructura y no el fondo homogéneo.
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
        # Masa que acumula el 10 % de píxeles más calientes. 0,10 sería un mapa uniforme;
        # 1,00, todo el peso en una décima parte de la imagen. Mide concentración, no área:
        # contar los píxeles sobre el percentil 90 daría 0,10 siempre, por definición.
        "cam_concentration": round(float(cam_norm[cam_norm >= np.percentile(cam_norm, 90)].sum()), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Análisis Grad-CAM")
    parser.add_argument("--experiment", default="tuned", choices=["baseline", "tuned"])
    parser.add_argument("--quant-samples", type=int, default=200, help="Imágenes para el análisis cuantitativo")
    args = parser.parse_args()
    apply_report_style()

    cfg = load_config()
    set_seed(cfg["seed"])
    data_cfg = cfg["data"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, exp_cfg, _ = load_trained(cfg, args.experiment, device.type)
    target_layer = feature_module(model, exp_cfg["arch"])
    LOGGER.info("Capa objetivo de Grad-CAM: %s", type(target_layer).__name__)

    results = json.loads(resolve(f"artifacts/logs/{args.experiment}_results.json").read_text(encoding="utf-8"))
    threshold = results["threshold"]
    predictions = pd.read_csv(resolve(f"artifacts/logs/{args.experiment}_test_predictions.csv"))

    raw_root = resolve(data_cfg["raw_root"])
    eval_tf = build_transforms("test", data_cfg)
    full_ds = OilPalmDataset(data_cfg["manifest"], data_cfg["raw_root"], "test", eval_tf)
    path_to_index = {p: i for i, p in enumerate(full_ds.paths)}

    def load_pair(rel_path: str) -> tuple[torch.Tensor, np.ndarray]:
        """Devuelve el tensor normalizado y la imagen original en RGB uint8."""
        from PIL import Image

        tensor, _ = full_ds[path_to_index[rel_path]]
        with Image.open(raw_root / rel_path) as im:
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
            # Se explica siempre la clase "con_palma": así los mapas son comparables entre casos.
            cam, logits = cam_engine(batch, class_index=1)
            cam = cam[0]
            stats = structure_score(cam, original)
            records.append({
                "caso": case_name, "path": row.path, "original_id": row.original_id,
                "etiqueta": CLASS_NAMES[int(row.label)], "prediccion": CLASS_NAMES[int(row.pred)],
                "prob_con_palma": round(float(row.prob), 4), "score_anotador": float(row.score),
                "anio": int(row.year), **stats,
            })
            panels.append((case_name, original, cam, overlay_heatmap(original, cam), row))
    cam_engine.close()

    # Verificación cruzada: la variante funcional (la que usa la API) debe dar lo mismo.
    tensor, _ = load_pair(panels[0][4].path)
    functional = gradcam_functional(model, target_layer, tensor.unsqueeze(0).to(device), class_index=1)[0]
    agreement = {
        "max_abs_diff_hooks_vs_funcional": float(np.abs(functional - panels[0][2]).max()),
        "correlacion": float(np.corrcoef(functional.ravel(), panels[0][2].ravel())[0, 1]),
    }
    LOGGER.info("Verificación hooks vs variante funcional: %s", agreement)

    # Análisis cuantitativo separando aciertos y fallos. Una muestra aleatoria del test
    # casi no contiene errores (el modelo acierta el 99 %), así que no permitiría comparar
    # ambos grupos: se toman TODOS los fallos más una muestra de aciertos.
    errors = predictions[predictions.pred != predictions.label]
    hits = predictions[predictions.pred == predictions.label]
    n_hits = max(0, min(args.quant_samples, len(predictions)) - len(errors))
    sample = pd.concat([errors, hits.sample(min(n_hits, len(hits)), random_state=cfg["seed"])])
    LOGGER.info("Muestra cuantitativa: %d fallos (todos) + %d aciertos", len(errors), len(sample) - len(errors))
    quant: list[dict] = []
    cam_engine = GradCAM(model, target_layer)
    for _, row in sample.iterrows():
        tensor, original = load_pair(row.path)
        cam, _ = cam_engine(tensor.unsqueeze(0).to(device), class_index=1)
        quant.append({
            "etiqueta": int(row.label), "prediccion": int(row.pred),
            "correcto": int(row.label == row.pred), **structure_score(cam[0], original),
        })
    cam_engine.close()
    quant_frame = pd.DataFrame(quant)
    cols = ["edge_focus_ratio", "cam_mass_on_edges", "cam_concentration"]
    by_outcome = quant_frame.groupby(["etiqueta", "correcto"])[cols].agg(["mean", "count"]).round(3)
    # Comparación directa acierto/fallo, que es la que pone a prueba la predicción 4.5.
    by_correct = quant_frame.groupby("correcto")[cols].agg(["mean", "std", "count"]).round(3)
    LOGGER.info("\nEnfoque del mapa por resultado:\n%s", by_outcome.to_string())
    LOGGER.info("\nAciertos (1) frente a fallos (0):\n%s", by_correct.to_string())

    # Figura con los cuatro casos exigidos.
    out_dir = ensure_dir("reports/figures")
    show = [p for p in panels if p[0] in ("verdaderos_positivos", "falsos_negativos", "falsos_positivos")][:6]
    # Rótulos en inglés: la figura se inserta en el informe en inglés.
    caso_en = {"verdaderos_positivos": "true positive",
               "falsos_negativos": "false negative",
               "falsos_positivos": "false positive",
               "baja_confianza": "low confidence"}
    clase_en = {0: "no_palm", 1: "palm"}
    fig, axes = plt.subplots(2, len(show), figsize=(2.9 * len(show), 6.6), constrained_layout=True)
    for col, (case_name, original, cam, blended, row) in enumerate(show):
        axes[0, col].imshow(original)
        axes[0, col].set_title(
            f"{caso_en.get(case_name, case_name)}\n"
            f"actual: {clase_en[int(row.label)]} · predicted: {clase_en[int(row.pred)]}\n"
            f"p(palm) = {row.prob:.3f}", fontsize=8)
        axes[0, col].axis("off")
        im = axes[1, col].imshow(blended)
        axes[1, col].set_title("Grad-CAM for class palm", fontsize=8)
        axes[1, col].axis("off")
    fig.suptitle(
        f"Grad-CAM on the final convolutional feature map ({exp_cfg['arch']})\n"
        "top row: input tile · bottom row: heat map overlaid (red = raises the palm logit)",
        fontsize=10)
    fig.savefig(out_dir / f"gradcam_casos_{args.experiment}.png")
    plt.close(fig)

    frame = pd.DataFrame(records)
    frame.to_csv(resolve(f"artifacts/logs/gradcam_casos_{args.experiment}.csv"), index=False)
    save_json({
        "experiment": args.experiment, "arch": exp_cfg["arch"],
        "target_layer": type(target_layer).__name__, "threshold": threshold,
        "cases": records, "cross_check_hooks_vs_functional": agreement,
        "quantitative_by_outcome": json.loads(by_outcome.to_json()),
        "quantitative_hits_vs_errors": json.loads(by_correct.to_json()),
        "quantitative_overall": quant_frame[["edge_focus_ratio", "cam_mass_on_edges"]].mean().round(4).to_dict(),
        "quant_samples": len(quant_frame),
    }, f"artifacts/logs/gradcam_{args.experiment}.json")
    LOGGER.info("\n%s", frame[["caso", "etiqueta", "prediccion", "prob_con_palma", "edge_focus_ratio"]].to_string(index=False))
    LOGGER.info("Figura: %s", out_dir / f"gradcam_casos_{args.experiment}.png")


if __name__ == "__main__":
    main()
