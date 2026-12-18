"""Package the deliverables of Assignment VI into reproducible archives.

The brief asks for an end-to-end codebase, the ONNX artifacts, the service and the
technical report. This script collects them into archives that can be handed in or
uploaded directly, without copying anything by hand:

``7_report/latex.zip``
    Everything LaTeX needs, flattened the way Overleaf expects: the report sources at
    the archive root and the images under ``figures/``. Upload it with
    *New Project -> Upload Project*; both language versions are included and the main
    document is chosen in the Overleaf menu.

``7_report/submission_artifacts.zip``
    The exported ONNX models (FP32 and the quantized variants), every metric and log
    file, the stress-test measurements, the figures, the data split manifest and the
    report sources. Training checkpoints are excluded: they are several hundred
    megabytes of optimiser state that nothing downstream reads, and the ONNX export
    plus the logged metrics reproduce every number in the report.

``7_report/trained_weights.zip`` (only with ``--with-checkpoints``)
    The best checkpoint of each of the fifteen training runs, for a marker who wants the
    weights themselves. It is kept apart from the artifact archive because it is an order
    of magnitude larger, and it exceeds what a single file may be on GitHub, so it is not
    pushed: hand it over directly.

Usage:
    python -m scripts.make_submission
    python -m scripts.make_submission --with-checkpoints   # also write trained_weights.zip
"""
from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

from src.utils.common import get_logger, resolve

LOGGER = get_logger(__name__)

#: Report sources placed at the root of the LaTeX archive.
LATEX_SOURCES = ("7_report/latex", "internal_es/docs/latex_es")

#: Sections copied verbatim into the artifact archive, as (source, prefix) pairs.
ARTIFACT_TREES = (
    ("5_models/onnx", "5_models/onnx"),
    ("5_models/quant", "5_models/quant"),
    ("6_results/logs", "6_results/logs"),
    ("6_results/stress", "6_results/stress"),
    ("6_results/figures", "6_results/figures"),
    ("7_report", "7_report"),
    ("3_notebooks", "3_notebooks"),
)

#: Figures are rendered into 6_results/figures and must reach the report unchanged. The
#: copy used to be manual, and a stale copy once shipped a figure that contradicted its
#: own caption, so it is done here instead.
FIGURE_SOURCE = "6_results/figures"
FIGURE_TARGET = "7_report/latex/figures"

#: Files that must never enter an archive, whatever tree they are found in.
EXCLUDED_SUFFIXES = (".pt", ".zip", ".pyc")
EXCLUDED_NAMES = ("__pycache__", ".pytest_cache", ".ipynb_checkpoints",
                  "study",            # intermediate models of the mixed-precision search
                  ".ipynb_checkpoints")

#: Intermediate ONNX models that nothing downstream reads.
EXCLUDED_FILES = ("tuned_prepared.onnx",)


def _keep(path: Path, allow_checkpoints: bool) -> bool:
    """Decide whether a file belongs in an archive."""
    if any(part in EXCLUDED_NAMES for part in path.parts):
        return False
    if path.name in EXCLUDED_FILES:
        return False
    if path.name.startswith("_"):   # scratch console captures, as in .gitignore
        return False
    if path.suffix == ".pt":
        return allow_checkpoints
    return path.suffix not in EXCLUDED_SUFFIXES


def sync_figures() -> int:
    """Copy every rendered figure into the report's figure directory."""
    source, target = resolve(FIGURE_SOURCE), resolve(FIGURE_TARGET)
    if not source.exists():
        LOGGER.warning("%s does not exist; figures not synchronised", FIGURE_SOURCE)
        return 0
    target.mkdir(parents=True, exist_ok=True)
    copied = 0
    for figure in sorted(source.glob("*.png")):
        destination = target / figure.name
        if not destination.exists() or destination.read_bytes() != figure.read_bytes():
            shutil.copy2(figure, destination)
            LOGGER.info("figure updated: %s", figure.name)
        copied += 1
    return copied


def build_latex_archive(out: Path) -> int:
    """Write the Overleaf archive: report sources at the root, images under figures/."""
    written = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for source in LATEX_SOURCES:
            root = resolve(source)
            if not root.exists():
                LOGGER.warning("%s does not exist, skipped", source)
                continue
            for path in sorted(root.rglob("*")):
                if not path.is_file() or not _keep(path, allow_checkpoints=False):
                    continue
                # Overleaf compiles the sources itself, so a PDF sitting next to them is
                # dead weight and would be overwritten on the first build anyway.
                if path.suffix.lower() == ".pdf":
                    continue
                relative = path.relative_to(root)
                # Both language versions share one figures/ directory, and the Spanish
                # source is renamed so the two .tex files can live side by side.
                if relative.parts[0] == "figures":
                    arcname = Path(*relative.parts)
                elif "latex_es" in source:
                    arcname = Path(f"{path.stem}_ES{path.suffix}")
                else:
                    arcname = relative
                name = arcname.as_posix()
                if name in zf.namelist():
                    continue
                zf.write(path, name)
                written += 1
    return written


def build_artifact_archive(out: Path, allow_checkpoints: bool) -> int:
    """Write the archive of measured artifacts: models, metrics, logs and figures."""
    written = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for source, prefix in ARTIFACT_TREES:
            root = resolve(source)
            if not root.exists():
                LOGGER.warning("%s does not exist, skipped", source)
                continue
            for path in sorted(root.rglob("*")):
                if not path.is_file() or not _keep(path, allow_checkpoints):
                    continue
                name = (Path(prefix) / path.relative_to(root)).as_posix()
                if name in zf.namelist():
                    continue
                zf.write(path, name)
                written += 1
        manifest = resolve("1_data/splits/split_manifest.csv")
        if manifest.exists():
            zf.write(manifest, "1_data/splits/split_manifest.csv")
            written += 1
        if allow_checkpoints:
            checkpoints = resolve("5_models/checkpoints")
            for path in sorted(checkpoints.glob("*_best.pt")):
                zf.write(path, f"5_models/checkpoints/{path.name}")
                written += 1
    return written


def build_weights_archive(out: Path) -> int:
    """Write the archive of the best checkpoint of every training run.

    Stored, not deflated: a ``.pt`` file is already a compressed container, so deflating
    it costs minutes and saves almost nothing.
    """
    checkpoints = resolve("5_models/checkpoints")
    if not checkpoints.exists():
        LOGGER.warning("%s does not exist, no weights archive written", checkpoints)
        return 0
    written = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as zf:
        for path in sorted(checkpoints.glob("*_best.pt")):
            zf.write(path, f"5_models/checkpoints/{path.name}")
            written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Package the Assignment VI deliverables")
    parser.add_argument("--with-checkpoints", action="store_true",
                        help="also write trained_weights.zip with the *_best.pt weights "
                             "(a few hundred MB)")
    args = parser.parse_args()

    LOGGER.info("%d figures checked against %s", sync_figures(), FIGURE_TARGET)

    latex_out = resolve("7_report/latex.zip")
    count = build_latex_archive(latex_out)
    LOGGER.info("%s: %d files, %.1f MB", latex_out.name, count, latex_out.stat().st_size / 1e6)

    # The artifact archive stays lean; the weights get an archive of their own.
    artifacts_out = resolve("7_report/submission_artifacts.zip")
    count = build_artifact_archive(artifacts_out, allow_checkpoints=False)
    LOGGER.info("%s: %d files, %.1f MB", artifacts_out.name, count,
                artifacts_out.stat().st_size / 1e6)

    if args.with_checkpoints:
        weights_out = resolve("7_report/trained_weights.zip")
        count = build_weights_archive(weights_out)
        LOGGER.info("%s: %d files, %.1f MB", weights_out.name, count,
                    weights_out.stat().st_size / 1e6)


if __name__ == "__main__":
    main()
