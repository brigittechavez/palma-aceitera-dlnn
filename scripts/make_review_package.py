"""Arma la carpeta que revisa visualmente el compañero con experiencia en teledetección.

Produce, para cada baldosa seleccionada, un panel con la imagen original y el mapa Grad-CAM
superpuesto, más una planilla donde él anota su veredicto. La selección es **estratificada
por tipo de caso** (aciertos, falsos positivos, falsos negativos y casos de baja confianza),
porque una muestra al azar de este test contendría 1 error cada 114 imágenes.

El resultado va a `revision_equipo/`, lista para copiar a Drive.

Uso:
    python -m scripts.make_review_package --experiment tuned --por-caso 10
"""
from __future__ import annotations

import argparse
import json
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.data.dataset import OilPalmDataset
from src.data.transforms import build_transforms
from src.gradcam.gradcam import GradCAM, overlay_heatmap
from src.models.factory import feature_module
from src.utils.common import ensure_dir, get_logger, load_config, resolve, set_seed
from scripts.export_onnx import load_trained

LOGGER = get_logger(__name__)
CLASS_NAMES = {0: "sin_palma", 1: "con_palma"}


def select_for_review(frame: pd.DataFrame, threshold: float, per_case: int, seed: int) -> pd.DataFrame:
    """Muestra estratificada por tipo de caso, con el motivo anotado en cada fila."""
    frame = frame.copy()
    frame["correcto"] = frame.pred == frame.label
    frame["distancia_umbral"] = (frame.prob - threshold).abs()

    grupos = {
        "acierto_con_palma": frame[(frame.label == 1) & frame.correcto].nlargest(per_case, "prob"),
        "acierto_sin_palma": frame[(frame.label == 0) & frame.correcto].nsmallest(per_case, "prob"),
        "falso_positivo": frame[(frame.label == 0) & ~frame.correcto].nlargest(per_case, "prob"),
        "falso_negativo": frame[(frame.label == 1) & ~frame.correcto].nsmallest(per_case, "prob"),
        "baja_confianza": frame.nsmallest(per_case, "distancia_umbral"),
        "anotador_dudoso": frame[frame.score < 0.6].sample(
            min(per_case, int((frame.score < 0.6).sum())), random_state=seed),
    }
    partes = []
    for caso, sub in grupos.items():
        sub = sub.copy()
        sub["caso"] = caso
        partes.append(sub)
    out = pd.concat(partes).drop_duplicates(subset="path", keep="first").reset_index(drop=True)
    return out


def make_panel(original: np.ndarray, cam: np.ndarray, titulo: str, out_path) -> None:
    """Panel de dos vistas: original y mapa de calor superpuesto."""
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.0), constrained_layout=True)
    axes[0].imshow(original)
    axes[0].set_title("Imagen original", fontsize=10)
    axes[1].imshow(overlay_heatmap(original, cam))
    axes[1].set_title("Dónde mira el modelo (Grad-CAM)", fontsize=10)
    for ax in axes:
        ax.axis("off")
    fig.suptitle(titulo, fontsize=10)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Paquete de revisión visual para el equipo")
    parser.add_argument("--experiment", default="tuned")
    parser.add_argument("--por-caso", type=int, default=10, help="Imágenes por tipo de caso")
    parser.add_argument("--salida", default="revision_equipo")
    args = parser.parse_args()

    cfg = load_config()
    set_seed(cfg["seed"])
    data_cfg = cfg["data"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, exp_cfg, _ = load_trained(cfg, args.experiment, device.type)
    target_layer = feature_module(model, exp_cfg["arch"])
    results = json.loads(resolve(f"artifacts/logs/{args.experiment}_results.json").read_text(encoding="utf-8"))
    threshold = float(results["threshold"])

    predictions = pd.read_csv(resolve(f"artifacts/logs/{args.experiment}_test_predictions.csv"))
    seleccion = select_for_review(predictions, threshold, args.por_caso, int(cfg["seed"]))
    LOGGER.info("Seleccionadas %d baldosas: %s", len(seleccion), seleccion.caso.value_counts().to_dict())

    raw_root = resolve(data_cfg["raw_root"])
    full_ds = OilPalmDataset(data_cfg["manifest"], data_cfg["raw_root"], "test",
                             build_transforms("test", data_cfg))
    path_to_index = {p: i for i, p in enumerate(full_ds.paths)}

    out_dir = ensure_dir(args.salida)
    img_dir = ensure_dir(f"{args.salida}/imagenes")
    for viejo in img_dir.glob("*.png"):
        viejo.unlink()

    cam_engine = GradCAM(model, target_layer)
    filas = []
    for orden, row in enumerate(seleccion.itertuples(), start=1):
        tensor, _ = full_ds[path_to_index[row.path]]
        with Image.open(raw_root / row.path) as im:
            original = np.asarray(im.convert("RGB"))
        cam, _ = cam_engine(tensor.unsqueeze(0).to(device), class_index=1)

        ident = f"{orden:03d}_{row.caso}"
        confianza = row.prob if row.pred == 1 else 1 - row.prob
        titulo = (f"[{ident}]  el modelo dice: {CLASS_NAMES[int(row.pred)]}  "
                  f"(confianza {confianza:.1%})")
        make_panel(original, cam[0], titulo, img_dir / f"{ident}.png")

        filas.append({
            "id": ident,
            "archivo": f"imagenes/{ident}.png",
            "tipo_de_caso": row.caso,
            "modelo_dice": CLASS_NAMES[int(row.pred)],
            "confianza_del_modelo": round(float(confianza), 4),
            "confianza_del_anotador_original": round(float(row.score), 4),
            "anio": int(row.year),
            # Columnas que completa el revisor. Se dejan vacías a propósito: ver LEEME.md.
            "hay_palma_realmente": "",
            "el_mapa_senala_la_palma": "",
            "comentario": "",
        })

    cam_engine.close()
    planilla = pd.DataFrame(filas)
    planilla.to_csv(out_dir / "revision.csv", index=False, encoding="utf-8-sig")

    # La etiqueta verdadera va en un archivo aparte para que el revisor no la vea antes de
    # dar su veredicto: si la viera, su revisión dejaría de ser independiente.
    clave = seleccion[["path", "label", "pred", "prob", "score"]].copy()
    clave.insert(0, "id", planilla.id.values)
    ensure_dir(f"{args.salida}/_clave")
    clave.to_csv(out_dir / "_clave" / "etiquetas_reales.csv", index=False)

    shutil.copy(resolve("docs/resultados.md"), out_dir / "resultados_del_modelo.md")
    LOGGER.info("Paquete listo en %s (%d imágenes)", out_dir, len(planilla))


if __name__ == "__main__":
    main()
