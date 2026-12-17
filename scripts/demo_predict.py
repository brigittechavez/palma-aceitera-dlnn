"""Demonstration client: classify unseen images and save the Grad-CAM overlay.

Works either against the running API or by executing the model in-process.

Usage:
    python -m scripts.demo_predict --image path/to/image.jpg --show
    python -m scripts.demo_predict --image path/to/image.jpg --local
    python -m scripts.demo_predict --dir demo_set/
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
from pathlib import Path
from typing import Any

from PIL import Image

from src.utils.common import ensure_dir, get_logger, load_config

LOGGER = get_logger(__name__)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def predict_via_api(image_path: Path, base_url: str, gradcam: bool = True) -> dict:
    """Send the image to the API and return its JSON response."""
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


def predict_local(image_path: Path, bundle: Any, gradcam: bool = True) -> dict:
    """Run the model in-process, without the API.

    Args:
        image_path: image to classify.
        bundle: a :class:`src.api.inference.ModelBundle`, loaded once by the caller.
        gradcam: also compute the Grad-CAM overlay.

    Returns:
        A response with the same schema as ``/predict``.
    """
    from src.api.inference import compute_overlay, predict_array, preprocess

    data_cfg = bundle.config["data"]
    image = Image.open(image_path)
    tensor = preprocess(image, int(data_cfg["image_size"]), data_cfg["mean"], data_cfg["std"])
    result = predict_array(bundle, tensor)
    if gradcam:
        result["gradcam_png_base64"] = compute_overlay(bundle, tensor, image, result["predicted_index"])
    return result


def save_overlay(result: dict, image_path: Path, out_dir: Path) -> Path | None:
    """Decode the base64 overlay and save it side by side with the original image.

    Returns:
        Path of the saved comparison, or ``None`` if the response has no overlay.
    """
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
    """Log the prediction in a human-readable form."""
    probabilities = result["probabilities"]
    LOGGER.info("=" * 62)
    LOGGER.info("Image: %s", image_path.name)
    LOGGER.info("Prediction: %s  (confidence %.1f%%)", result["predicted_class"], 100 * result["confidence"])
    for name, probability in probabilities.items():
        bar = "#" * int(round(40 * probability))
        LOGGER.info("  %-12s %6.2f%%  %s", name, 100 * probability, bar)
    LOGGER.info("Decision threshold: %.4f", result["threshold"])
    if result.get("low_confidence"):
        LOGGER.warning("  LOW CONFIDENCE: the image may lie outside the training distribution")
    if "timing_ms" in result:
        LOGGER.info("Timing (ms): %s", result["timing_ms"])


def open_file(path: Path) -> None:
    """Open a file with the system viewer."""
    if hasattr(os, "startfile"):
        os.startfile(path)  # noqa: S606 - Windows system viewer
    else:
        import webbrowser

        webbrowser.open(path.resolve().as_uri())


def parse_args(parser: argparse.ArgumentParser) -> argparse.Namespace:
    parser.add_argument("--image", type=Path, help="a single image")
    parser.add_argument("--dir", type=Path, help="a folder of images")
    parser.add_argument("--local", action="store_true", help="run the model in-process instead of calling the API")
    parser.add_argument("--experiment", default="tuned")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--no-gradcam", action="store_true")
    parser.add_argument("--show", action="store_true", help="open the result when done")
    return parser.parse_args()


def main() -> None:
    parser = argparse.ArgumentParser(description="Prediction demonstration on unseen images")
    args = parse_args(parser)
    if not args.image and not args.dir:
        parser.error("Provide --image or --dir")

    cfg = load_config()
    positive = cfg["data"]["class_names"][1]
    base_url = args.base_url or f"http://{cfg['api']['host']}:{cfg['api']['port']}"
    out_dir = ensure_dir(Path(cfg["paths"]["figures"]) / "demo")

    paths = [args.image] if args.image else sorted(
        p for p in args.dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES
    )
    if not paths:
        parser.error(f"No images found in {args.dir}")

    bundle = None
    if args.local:
        from src.api.inference import load_bundle

        bundle = load_bundle(args.experiment)  # loaded once for all images

    summary = []
    for path in paths:
        result = (predict_local(path, bundle, not args.no_gradcam) if args.local
                  else predict_via_api(path, base_url, not args.no_gradcam))
        report(result, path)
        saved = save_overlay(result, path, out_dir)
        if saved:
            LOGGER.info("Comparison saved to %s", saved)
            if args.show:
                open_file(saved)
        summary.append({
            "image": path.name, "prediction": result["predicted_class"],
            "confidence": round(result["confidence"], 4),
            f"p_{positive}": round(result["probabilities"][positive], 4),
            "low_confidence": result.get("low_confidence"),
        })

    if len(summary) > 1:
        out_json = out_dir / "demo_summary.json"
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        LOGGER.info("Summary of %d images written to %s", len(summary), out_json)


if __name__ == "__main__":
    main()
