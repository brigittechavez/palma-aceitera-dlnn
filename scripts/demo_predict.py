"""Cliente de demostración: predice sobre una imagen y guarda el overlay Grad-CAM.

Pensado para la defensa en vivo, cuando el panel entrega una imagen que el modelo no ha
visto. Puede consultar la API o ejecutar el modelo directamente.

Uso:
    python -m scripts.demo_predict --image ruta/a/imagen.jpg --show
    python -m scripts.demo_predict --image ruta/a/imagen.jpg --local
    python -m scripts.demo_predict --dir demo_set/
"""
from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

from PIL import Image

from src.utils.common import ensure_dir, get_logger, load_config

LOGGER = get_logger(__name__)


def predict_via_api(image_path: Path, base_url: str, gradcam: bool = True) -> dict:
    """Envía la imagen a la API y devuelve la respuesta."""
    import httpx

    with open(image_path, "rb") as fh:
        response = httpx.post(
            f"{base_url}/predict",
            files={"file": (image_path.name, fh.read(), "image/jpeg")},
            params={"gradcam": str(gradcam).lower()},
            timeout=120.0,
        )
    response.raise_for_status()
    return response.json()


def predict_local(image_path: Path, experiment: str, gradcam: bool = True) -> dict:
    """Ejecuta el modelo directamente, sin pasar por la API (plan B para la demo)."""
    from src.api.inference import compute_overlay, load_bundle, predict_array, preprocess

    bundle = load_bundle(experiment)
    data_cfg = bundle.config["data"]
    image = Image.open(image_path)
    tensor = preprocess(image, int(data_cfg["image_size"]), data_cfg["mean"], data_cfg["std"])
    result = predict_array(bundle, tensor)
    if gradcam:
        result["gradcam_png_base64"] = compute_overlay(bundle, tensor, image, result["predicted_index"])
    return result


def save_overlay(result: dict, image_path: Path, out_dir: Path) -> Path | None:
    """Decodifica el overlay base64 y lo guarda junto a la imagen original."""
    encoded = result.get("gradcam_png_base64")
    if not encoded:
        return None
    overlay = Image.open(io.BytesIO(base64.b64decode(encoded)))
    original = Image.open(image_path).convert("RGB")
    canvas = Image.new("RGB", (original.width + overlay.width + 12, max(original.height, overlay.height)), "white")
    canvas.paste(original, (0, 0))
    canvas.paste(overlay, (original.width + 12, 0))
    out_path = out_dir / f"demo_{image_path.stem}.png"
    canvas.save(out_path)
    return out_path


def report(result: dict, image_path: Path) -> None:
    """Imprime la predicción de forma legible para la defensa."""
    probabilities = result["probabilities"]
    LOGGER.info("=" * 62)
    LOGGER.info("Imagen: %s", image_path.name)
    LOGGER.info("Predicción: %s  (confianza %.1f%%)", result["predicted_class"], 100 * result["confidence"])
    for name, probability in probabilities.items():
        bar = "#" * int(round(40 * probability))
        LOGGER.info("  %-12s %6.2f%%  %s", name, 100 * probability, bar)
    LOGGER.info("Umbral de decisión: %.4f", result["threshold"])
    if result.get("low_confidence"):
        LOGGER.warning("  BAJA CONFIANZA: la imagen podría estar fuera de la distribución de entrenamiento")
    if "timing_ms" in result:
        LOGGER.info("Tiempos (ms): %s", result["timing_ms"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Demostración de predicción")
    parser.add_argument("--image", type=Path, help="Una imagen")
    parser.add_argument("--dir", type=Path, help="Carpeta con imágenes")
    parser.add_argument("--local", action="store_true", help="Sin API: ejecuta el modelo directamente")
    parser.add_argument("--experiment", default="tuned")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--no-gradcam", action="store_true")
    parser.add_argument("--show", action="store_true", help="Abre el resultado al terminar")
    args = parser.parse_args()

    if not args.image and not args.dir:
        parser.error("Indica --image o --dir")

    cfg = load_config()
    base_url = args.base_url or f"http://{cfg['api']['host']}:{cfg['api']['port']}"
    out_dir = ensure_dir("reports/figures/demo")

    paths = [args.image] if args.image else sorted(
        p for p in args.dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    )
    if not paths:
        parser.error(f"No se encontraron imágenes en {args.dir}")

    summary = []
    for path in paths:
        result = (predict_local(path, args.experiment, not args.no_gradcam) if args.local
                  else predict_via_api(path, base_url, not args.no_gradcam))
        report(result, path)
        saved = save_overlay(result, path, out_dir)
        if saved:
            LOGGER.info("Comparación guardada en %s", saved)
            if args.show:
                import os

                os.startfile(saved)  # noqa: S606 - abrir el visor del sistema en la demo
        summary.append({
            "imagen": path.name, "prediccion": result["predicted_class"],
            "confianza": round(result["confidence"], 4),
            "p_con_palma": round(result["probabilities"]["con_palma"], 4),
            "baja_confianza": result.get("low_confidence"),
        })

    if len(summary) > 1:
        out_json = out_dir / "demo_resumen.json"
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        LOGGER.info("\nResumen de %d imágenes guardado en %s", len(summary), out_json)


if __name__ == "__main__":
    main()
